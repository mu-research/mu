"""Fused LayerNorm through the region IR (Stage 3A, slice 2)."""

import ctypes

import numpy as np
import pytest

from mu.backends.c.region import lower_region
from mu.backends.c.runtime import compile_source
from mu.dtype import dtypes
from mu.executor.interpreter import Executor
from mu.nn import LayerNorm
from mu.region_builders import layernorm_region
from mu.stitch import Stitch
from mu.tensor.core import Tensor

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
    return {buf.name: list(arr) for buf, arr in zip(region.buffers, arrays)}, src


def _numpy_ref(x, weight=None, bias=None, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    out = (x - mu) / np.sqrt(var + eps)
    if weight is not None:
        out = out * weight
    if bias is not None:
        out = out + bias
    return out


def test_region_layernorm_matches_numpy():
    rows, cols = 4, 6
    rng = np.random.default_rng(0)
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    region = layernorm_region(rows, cols, elementwise_affine=False)
    got, src = _run(region, x=x.reshape(-1).tolist())
    want = _numpy_ref(x.astype(np.float64))
    assert np.allclose(
        np.asarray(got["out"]).reshape(rows, cols), want, rtol=1e-4, atol=1e-5
    )
    assert src.count("void kernel(") == 1
    assert "dispatch" not in src


def test_region_layernorm_affine_matches_numpy():
    rows, cols = 3, 5
    rng = np.random.default_rng(1)
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    w = rng.standard_normal(cols).astype(np.float32)
    b = rng.standard_normal(cols).astype(np.float32)
    region = layernorm_region(rows, cols)
    got, _ = _run(
        region,
        x=x.reshape(-1).tolist(),
        weight=w.tolist(),
        bias=b.tolist(),
    )
    want = _numpy_ref(x.astype(np.float64), w.astype(np.float64), b.astype(np.float64))
    assert np.allclose(
        np.asarray(got["out"]).reshape(rows, cols), want, rtol=1e-4, atol=1e-5
    )


def test_region_layernorm_matches_composed():
    rows, cols = 2, 4
    x = [[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 2.0, 0.25]]
    ln = LayerNorm(cols)
    composed = Executor(Stitch(ln(Tensor(x)).node)).run().data
    region = layernorm_region(rows, cols)
    got, _ = _run(
        region,
        x=[v for row in x for v in row],
        weight=[1.0] * cols,
        bias=[0.0] * cols,
    )
    assert np.allclose(got["out"], composed, rtol=1e-4, atol=1e-5)


def test_region_layernorm_no_affine_has_two_buffers():
    region = layernorm_region(2, 3, elementwise_affine=False)
    assert [b.name for b in region.buffers] == ["out", "x"]


def test_region_layernorm_acc_dtype_is_explicit():
    region = layernorm_region(2, 3, acc_dtype=dtypes.float64)
    src = lower_region(region)
    assert "double mean_s_acc = 0;" in src
    assert "double sq_s_acc = 0;" in src
    assert "float mean_s = (float)mean_s_acc;" in src


def test_region_layernorm_rejects_bad_shapes():
    with pytest.raises(ValueError, match="rows"):
        layernorm_region(0, 4)
    with pytest.raises(ValueError, match="cols"):
        layernorm_region(4, 0)
