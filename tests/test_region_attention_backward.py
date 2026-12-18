"""Fused attention backward through the region IR (Stage 3B, builder)."""

import ctypes
import math

import numpy as np
import pytest

from mu.backends.c.region import lower_region
from mu.backends.c.runtime import compile_source
from mu.dtype import dtypes
from mu.regions import MaskSpec
from mu.region_builders import attention_backward_region

F32 = dtypes.float32


def _run(region, **inputs):
    src = lower_region(region)
    fn = compile_source(src).kernel
    arrays = []
    for buf in region.buffers:
        vals = inputs.get(buf.name, [0.0] * buf.numel)
        assert len(vals) == buf.numel
        arrays.append((ctypes.c_float * buf.numel)(*vals))
    fn.argtypes = [ctypes.POINTER(ctypes.c_float)] * len(region.buffers)
    fn.restype = None
    fn(*arrays)
    return {b.name: list(a) for b, a in zip(region.buffers, arrays)}, src


def _ref_forward(q, k, v, mask=None):
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = (q @ k.transpose(0, 2, 1)) * scale
    if mask is not None:
        scores = scores + mask
    scores = scores - scores.max(-1, keepdims=True)
    e = np.exp(scores)
    p = e / e.sum(-1, keepdims=True)
    return p @ v


def _ref_backward(q, k, v, dout, mask=None):
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = (q @ k.transpose(0, 2, 1)) * scale
    if mask is not None:
        scores = scores + mask
    scores = scores - scores.max(-1, keepdims=True)
    e = np.exp(scores)
    p = e / e.sum(-1, keepdims=True)
    dv = p.transpose(0, 2, 1) @ dout
    dp = dout @ v.transpose(0, 2, 1)
    dsum = (p * dp).sum(-1, keepdims=True)
    ds = p * (dp - dsum) * scale
    dq = ds @ k
    dk = ds.transpose(0, 2, 1) @ q
    return dq, dk, dv


def _make(bh, s, d, seed=0):
    rng = np.random.default_rng(seed)
    return [
        rng.standard_normal((bh, s, d)).astype(np.float32).astype(np.float64)
        for _ in range(4)
    ]


def _check(kind, br, bc, bh=2, s=8, d=4, seed=0):
    q, k, v, dout = _make(bh, s, d, seed)
    mask = None
    spec = MaskSpec()
    if kind == "additive":
        mask = (
            np.random.default_rng(seed + 1).standard_normal((s, s)).astype(np.float64)
        )
        spec = MaskSpec("additive", (s, s))
    elif kind == "causal":
        mask = np.triu(np.full((s, s), -np.inf), 1)
        spec = MaskSpec("causal")
    region = attention_backward_region(
        bh // 1, 1, s, d, query_tile=br, key_tile=bc, mask=spec
    )
    kwargs = {
        "q": q.reshape(-1).tolist(),
        "k": k.reshape(-1).tolist(),
        "v": v.reshape(-1).tolist(),
        "dout": dout.reshape(-1).tolist(),
    }
    if mask is not None:
        kwargs["mask"] = mask.reshape(-1).tolist()
    scale = 1.0 / math.sqrt(d)
    scores = (q @ k.transpose(0, 2, 1)) * scale
    if mask is not None:
        scores = scores + mask
    scores = scores - scores.max(-1, keepdims=True)
    e = np.exp(scores)
    p = e / e.sum(-1, keepdims=True)
    o32 = (p @ v).astype(np.float32)
    kwargs["o"] = o32.reshape(-1).tolist()
    got, src = _run(region, **kwargs)
    want_dq, want_dk, want_dv = _ref_backward(q, k, v, dout, mask)
    assert np.allclose(got["dq"], want_dq.reshape(-1), rtol=1e-4, atol=1e-5)
    assert np.allclose(got["dk"], want_dk.reshape(-1), rtol=1e-4, atol=1e-5)
    assert np.allclose(got["dv"], want_dv.reshape(-1), rtol=1e-4, atol=1e-5)
    assert src.count("void kernel(") == 1
    return region


@pytest.mark.parametrize("kind", ["none", "additive", "causal"])
def test_backward_region_matches_reference(kind):
    _check(kind, 4, 4)


@pytest.mark.parametrize(("br", "bc"), [(4, 2), (2, 4), (8, 8)])
def test_backward_tile_shapes(br, bc):
    _check("none", br, bc)


def test_backward_has_no_sxs_scratch():
    region = attention_backward_region(1, 1, 16, 4, query_tile=4, key_tile=4)
    assert all(buf.numel < 16 * 16 for buf in region.scratch)
    assert [b.name for b in region.buffers][:3] == ["dq", "dk", "dv"]
    assert "o" in {b.name for b in region.buffers}
    assert region.n_outputs == 3


def test_compiled_multi_output_region_runs():
    from mu.backends.c.runtime import compile_region
    from mu.storage import Buffer

    q, k, v, dout = _make(1, 8, 4, seed=11)
    region = attention_backward_region(1, 1, 8, 4, query_tile=4, key_tile=4)
    compiled = compile_region(region)
    o32 = _ref_forward(q, k, v).astype(np.float32)
    inputs = [
        Buffer(arr.reshape(-1).tolist(), dtypes.float32) for arr in (q, k, v, dout, o32)
    ]
    outs = compiled.run(inputs)
    assert len(outs) == 3
    want_dq, want_dk, want_dv = _ref_backward(q, k, v, dout)
    for out, want in zip(outs, (want_dq, want_dk, want_dv)):
        got = np.asarray(out.to_list(), dtype=np.float64).reshape(want.shape)
        assert np.allclose(got, want, rtol=1e-4, atol=1e-5)
    with pytest.raises(RuntimeError, match="input buffers"):
        compiled.run(inputs[:2])


def test_backward_rejects_bad_tiles():
    with pytest.raises(ValueError, match="divisible"):
        attention_backward_region(1, 1, 10, 4, query_tile=4, key_tile=4)
    with pytest.raises(ValueError, match="query_tile"):
        attention_backward_region(1, 1, 8, 4, query_tile=0, key_tile=4)


def _mu_autograd_grads(q_np, k_np, v_np, dout_np, mask_np=None):
    """Composed mu autograd: run loss = sum(out * dout) and read leaf grads."""
    from mu.executor.interpreter import Executor
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch
    from mu.tensor.core import Tensor

    q = Tensor(q_np.tolist(), requires_grad=True)
    k = Tensor(k_np.tolist(), requires_grad=True)
    v = Tensor(v_np.tolist(), requires_grad=True)
    scale = 1.0 / math.sqrt(q_np.shape[-1])
    scores = (q * scale).matmul(k.permute(0, 1, 3, 2))
    if mask_np is not None:
        scores = scores + Tensor(mask_np.tolist())
    out = scores.softmax(dim=3).matmul(v)
    st = Stitch(out.node)
    out_data = Executor(st).run_candidates(Scheduler(st).schedule(), backend="c").data
    loss = (out * Tensor(dout_np.tolist())).sum()
    loss.backward(backend="c")
    import numpy as np

    return (
        np.asarray(q.grad.data, dtype=np.float64).reshape(q_np.shape),
        np.asarray(k.grad.data, dtype=np.float64).reshape(k_np.shape),
        np.asarray(v.grad.data, dtype=np.float64).reshape(v_np.shape),
    ), out_data


def test_backward_region_matches_mu_autograd():
    import numpy as np

    q, k, v, dout = _make(1, 8, 4, seed=7)
    q_np = q.astype(np.float32)
    k_np = k.astype(np.float32)
    v_np = v.astype(np.float32)
    dout_np = dout.astype(np.float32)
    q4, k4, v4, d4 = (a.reshape(1, 1, 8, 4) for a in (q_np, k_np, v_np, dout_np))
    (mq, mk, mv), out = _mu_autograd_grads(q4, k4, v4, d4)
    out_f32 = np.asarray(out, dtype=np.float32).reshape(q_np.shape)
    region = attention_backward_region(1, 1, 8, 4, query_tile=4, key_tile=4)
    got, _ = _run(
        region,
        q=q_np.reshape(-1).tolist(),
        k=k_np.reshape(-1).tolist(),
        v=v_np.reshape(-1).tolist(),
        dout=dout_np.reshape(-1).tolist(),
        o=out_f32.reshape(-1).tolist(),
    )
    for name, want in (("dq", mq), ("dk", mk), ("dv", mv)):
        assert np.allclose(got[name], want.reshape(-1), rtol=1e-4, atol=1e-5)


def test_backward_region_matches_mu_autograd_causal():
    import numpy as np

    q, k, v, dout = _make(1, 8, 4, seed=8)
    mask_np = np.triu(np.full((8, 8), -np.inf, dtype=np.float32), 1)
    q_np = q.astype(np.float32)
    k_np = k.astype(np.float32)
    v_np = v.astype(np.float32)
    dout_np = dout.astype(np.float32)
    q4, k4, v4, d4 = (a.reshape(1, 1, 8, 4) for a in (q_np, k_np, v_np, dout_np))
    (mq, mk, mv), out = _mu_autograd_grads(q4, k4, v4, d4, mask_np.reshape(1, 1, 8, 8))
    out_f32 = np.asarray(out, dtype=np.float32).reshape(q_np.shape)
    region = attention_backward_region(
        1, 1, 8, 4, query_tile=4, key_tile=4, mask=MaskSpec("causal")
    )
    got, _ = _run(
        region,
        q=q_np.reshape(-1).tolist(),
        k=k_np.reshape(-1).tolist(),
        v=v_np.reshape(-1).tolist(),
        dout=dout_np.reshape(-1).tolist(),
        o=out_f32.reshape(-1).tolist(),
        mask=mask_np.reshape(-1).tolist(),
    )
    for name, want in (("dq", mq), ("dk", mk), ("dv", mv)):
        assert np.allclose(got[name], want.reshape(-1), rtol=1e-4, atol=1e-5)
