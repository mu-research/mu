"""C-local region schedule: cache tiling, flattened parallel chains (3.5a-1)."""

import ctypes
import platform

import numpy as np
import pytest

from mu.backends.c.region import lower_region
from mu.backends.c.runtime import compile_source
from mu.dtype import dtypes
from mu.region_builders import attention_backward_region, attention_region
from mu.region_ir import Buffer, Index, Matmul, Region

F32 = dtypes.float32


def _run(region, inputs, schedule):
    src = lower_region(region, matmul_schedule=schedule)
    fn = compile_source(src).kernel
    fn.argtypes = [ctypes.POINTER(ctypes.c_float)] * len(region.buffers)
    fn.restype = None
    arrays = []
    for buf in region.buffers:
        vals = inputs.get(buf.name)
        if vals is None:
            vals = [0.0] * buf.numel
        assert len(vals) == buf.numel
        arrays.append((ctypes.c_float * buf.numel)(*vals))
    fn(*arrays)
    return {b.name: list(a) for b, a in zip(region.buffers, arrays)}, src


def _matmul_region(m, n, k, a_strides, b_strides, c_strides):
    a = Buffer("a", (m, k), a_strides, F32)
    b = Buffer("b", (k, n), b_strides, F32)
    c = Buffer("c", (m, n), c_strides, F32)
    stage = Matmul(
        a,
        b,
        c,
        m,
        n,
        k,
        Index(),
        Index(),
        Index(),
        a_strides,
        b_strides,
        c_strides,
        F32,
    )
    return Region("mm", buffers=(c, a, b), body=(stage,))


@pytest.mark.parametrize(
    ("m", "n", "k", "a_strides", "b_strides", "c_strides"),
    [
        (1, 1, 1, (1, 1), (1, 1), (1, 1)),
        (3, 5, 7, (7, 1), (5, 1), (5, 1)),
        (4, 4, 4, (4, 1), (4, 1), (4, 1)),
        (5, 7, 3, (3, 1), (7, 1), (7, 1)),
        (17, 19, 13, (13, 1), (19, 1), (19, 1)),
        (32, 32, 64, (64, 1), (1, 64), (32, 1)),
        (32, 64, 32, (1, 32), (32, 1), (64, 1)),
        (64, 16, 32, (32, 1), (1, 16), (16, 1)),
        (5, 7, 3, (1, 5), (7, 1), (1, 5)),
    ],
)
def test_tuned_and_generic_matmul_bit_identical(
    m, n, k, a_strides, b_strides, c_strides
):
    region = _matmul_region(m, n, k, a_strides, b_strides, c_strides)
    rng = np.random.default_rng(m * 100 + n * 10 + k)
    inputs = {
        buf.name: rng.standard_normal(buf.numel).astype(np.float32).tolist()
        for buf in (region.buffers[1], region.buffers[2], region.buffers[0])
    }
    tuned, tuned_src = _run(region, inputs, "tuned")
    generic, generic_src = _run(region, inputs, "generic")
    assert tuned == generic
    assert "mu_mm_nc" in tuned_src
    assert "mu_mm_nc" not in generic_src


@pytest.mark.parametrize(
    ("m", "n", "k"), [(1, 1, 1), (5, 7, 3), (17, 19, 13), (32, 64, 32)]
)
def test_tuned_matmul_matches_numpy(m, n, k):
    region = _matmul_region(m, n, k, (k, 1), (n, 1), (n, 1))
    rng = np.random.default_rng(m + n + k)
    a = rng.standard_normal((m, k)).astype(np.float32)
    b = rng.standard_normal((k, n)).astype(np.float32)
    c0 = rng.standard_normal((m, n)).astype(np.float32)
    got, _ = _run(
        region,
        {
            "a": a.reshape(-1).tolist(),
            "b": b.reshape(-1).tolist(),
            "c": c0.reshape(-1).tolist(),
        },
        "tuned",
    )
    want = c0.astype(np.float64) + a.astype(np.float64) @ b.astype(np.float64)
    assert np.allclose(np.asarray(got["c"]).reshape(m, n), want, rtol=1e-4, atol=1e-5)


def test_region_rejects_unknown_matmul_schedule():
    region = _matmul_region(2, 2, 2, (2, 1), (2, 1), (2, 1))
    with pytest.raises(ValueError, match="matmul schedule"):
        lower_region(region, matmul_schedule="fast")


@pytest.mark.parametrize("kind", ["forward", "backward"])
def test_attention_regions_tuned_generic_bit_identical(kind):
    rng = np.random.default_rng(0)
    if kind == "forward":
        region = attention_region(1, 1, 12, 4, query_tile=4, key_tile=4)
    else:
        region = attention_backward_region(1, 1, 8, 4, query_tile=4, key_tile=4)
    inputs = {}
    for buf in region.buffers:
        if buf is region.buffers[0]:
            inputs[buf.name] = [0.0] * buf.numel
        else:
            inputs[buf.name] = (
                rng.standard_normal(buf.numel).astype(np.float32).tolist()
            )
    tuned, _ = _run(region, inputs, "tuned")
    generic, _ = _run(region, inputs, "generic")
    assert tuned == generic


@pytest.mark.skipif(
    platform.system() != "Darwin", reason="GCD threading is Darwin-only"
)
def test_flattened_parallel_chain_threads_and_matches_serial(monkeypatch):
    rng = np.random.default_rng(1)
    region = attention_region(2, 1, 8, 4, query_tile=4, key_tile=4)
    inputs = {
        b.name: rng.standard_normal(b.numel).astype(np.float32).tolist()
        for b in region.buffers[1:]
    }
    monkeypatch.setenv("MU_THREADS", "1")
    serial, serial_src = _run(region, inputs, "tuned")
    assert "dispatch_apply_f" not in serial_src
    monkeypatch.setenv("MU_THREADS", "2")
    threaded, threaded_src = _run(region, inputs, "tuned")
    assert threaded == serial
    # Two heads x two query tiles = four independent parallel tasks.
    assert "dispatch_apply_f(4," in threaded_src


@pytest.mark.skipif(
    platform.system() != "Darwin", reason="GCD threading is Darwin-only"
)
def test_backward_parallelizes_only_heads(monkeypatch):
    rng = np.random.default_rng(2)
    region = attention_backward_region(2, 1, 8, 4, query_tile=4, key_tile=4)
    inputs = {
        "dq": [0.0] * region.buffers[0].numel,
        "dk": [0.0] * region.buffers[1].numel,
        "dv": [0.0] * region.buffers[2].numel,
    }
    for b in region.buffers[3:]:
        inputs[b.name] = rng.standard_normal(b.numel).astype(np.float32).tolist()
    monkeypatch.setenv("MU_THREADS", "2")
    got, src = _run(region, inputs, "tuned")
    # The query-tile axis has loop-carried dk/dv accumulation, so only bh (2)
    # is threaded, not bh * query_tiles (4).
    assert "dispatch_apply_f(2," in src
    assert got["dk"] and got["dv"]
    seq_region = attention_backward_region(1, 1, 8, 4, query_tile=4, key_tile=4)
    inputs_single = {}
    for b in seq_region.buffers:
        if b.name in ("dq", "dk", "dv"):
            inputs_single[b.name] = [0.0] * b.numel
        else:
            inputs_single[b.name] = inputs[b.name][: b.numel]
    with_one, src_one = _run(seq_region, inputs_single, "tuned")
    assert "dispatch_apply_f" not in src_one
    assert with_one["dk"] == pytest.approx(got["dk"][: seq_region.buffers[1].numel])


def test_backward_query_tile_axis_is_serial():
    region = attention_backward_region(1, 1, 8, 4, query_tile=4, key_tile=4)
    # body[0] = bh parallel; body[0].body[1] = query-tile loop.
    assert region.body[0].axis.kind == "parallel"
    assert region.body[0].body[1].axis.kind == "serial"
