"""Fused attention through the region IR (Stage 3A, slice 3)."""

import ctypes
import math

import numpy as np
import pytest

from mu.backends.c.region import lower_region
from mu.backends.c.runtime import compile_source
from mu.dtype import dtypes
from mu.regions import MaskSpec
from mu.region_builders import attention_region

F32 = dtypes.float32


def _run(region, **inputs):
    src = lower_region(region)
    fn = compile_source(src).kernel
    arrays = []
    for buf in region.buffers:
        vals = inputs.get(buf.name)
        if vals is None:
            vals = [0.0] * buf.numel
        assert len(vals) == buf.numel
        arrays.append((ctypes.c_float * buf.numel)(*vals))
    fn.argtypes = [ctypes.POINTER(ctypes.c_float)] * len(region.buffers)
    fn.restype = None
    fn(*arrays)
    return {b.name: list(a) for b, a in zip(region.buffers, arrays)}, src


def _ref_attention(q, k, v, mask=None):
    """q, k, v: (BH, S, D) float64; mask: optional (S, S) additive."""
    d = q.shape[-1]
    scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(d)
    if mask is not None:
        scores = scores + mask
    scores = scores - scores.max(axis=-1, keepdims=True)
    p = np.exp(scores)
    p = p / p.sum(axis=-1, keepdims=True)
    return p @ v


def _make_inputs(bh, s, d, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((bh, s, d)).astype(np.float32) for _ in range(3)]


def _run_attention(region, q, k, v, mask=None):
    kwargs = {
        "q": q.reshape(-1).tolist(),
        "k": k.reshape(-1).tolist(),
        "v": v.reshape(-1).tolist(),
    }
    if mask is not None:
        kwargs["mask"] = mask.reshape(-1).tolist()
    got, src = _run(region, **kwargs)
    return np.asarray(got["out"], dtype=np.float64).reshape(q.shape), src


@pytest.mark.parametrize("kind", ["none", "additive", "causal"])
def test_attention_region_matches_reference(kind):
    bh, s, d = 2, 8, 4
    q, k, v = _make_inputs(bh, s, d, seed=2)
    mask = None
    spec = MaskSpec()
    if kind == "additive":
        mask = np.random.default_rng(3).standard_normal((s, s)).astype(np.float32)
        spec = MaskSpec("additive", (s, s))
    elif kind == "causal":
        mask = np.triu(np.full((s, s), -np.inf, dtype=np.float32), 1)
        spec = MaskSpec("causal")
    region = attention_region(bh // 1, 1, s, d, query_tile=4, key_tile=4, mask=spec)
    got, src = _run_attention(region, q, k, v, mask)
    want = _ref_attention(
        q.astype(np.float64),
        k.astype(np.float64),
        v.astype(np.float64),
        None if mask is None else mask.astype(np.float64),
    )
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)
    assert src.count("void kernel(") == 1


@pytest.mark.parametrize(("br", "bc"), [(4, 2), (2, 4), (8, 8)])
def test_attention_tile_shapes(br, bc):
    bh, s, d = 1, 8, 4
    q, k, v = _make_inputs(bh, s, d, seed=5)
    region = attention_region(1, 1, s, d, query_tile=br, key_tile=bc)
    got, _ = _run_attention(region, q, k, v)
    want = _ref_attention(
        q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
    )
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)


def test_attention_has_no_sxs_scratch():
    s = 16
    region = attention_region(1, 1, s, 4, query_tile=4, key_tile=4)
    assert all(buf.numel < s * s for buf in region.scratch)
    assert {b.name for b in region.buffers} == {"q", "k", "v", "out"}


def test_attention_mask_buffer_only_when_needed():
    none_region = attention_region(1, 1, 8, 4, query_tile=4, key_tile=4)
    assert "mask" not in {b.name for b in none_region.buffers}
    masked = attention_region(
        1, 1, 8, 4, query_tile=4, key_tile=4, mask=MaskSpec("causal")
    )
    assert "mask" in {b.name for b in masked.buffers}


def test_attention_rejects_non_divisible_tiles():
    with pytest.raises(ValueError, match="divisible"):
        attention_region(1, 1, 10, 4, query_tile=4, key_tile=4)
    with pytest.raises(ValueError, match="query_tile"):
        attention_region(1, 1, 8, 4, query_tile=0, key_tile=4)
