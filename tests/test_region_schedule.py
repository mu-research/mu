"""C-local region schedule: cache tiling, flattened parallel chains (3.5a-1)."""

import ctypes
import platform

import numpy as np
import pytest

from mu.backends.c.region import lower_region
from mu.backends.c.runtime import compile_source
from mu.dtype import dtypes
from mu.region_builders import attention_backward_region, attention_region
from mu.region_ir import (
    Axis,
    Buffer,
    Const,
    Elem,
    For,
    Index,
    Let,
    Load,
    Matmul,
    Reduce,
    Ref,
    Region,
    Store,
)
from mu.stitch import Op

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


def _flat_elementwise_region():
    x = Buffer("in0", (4, 6, 8), (48, 8, 1), F32)
    out = Buffer("out", (4, 6, 8), (48, 8, 1), F32)
    idx = (("i0", 48), ("i1", 8), ("i2", 1))
    leaf = (
        Let(
            "t",
            Elem(Op.ADD, (Load(x, Index(idx)), Const(1.0, F32)), F32),
        ),
        Store(out, Index(idx), Ref("t")),
    )
    body = (
        For(
            Axis("i0", 4),
            (For(Axis("i1", 6), (For(Axis("i2", 8), leaf),)),),
        ),
    )
    return Region("elementwise", buffers=(out, x), body=body)


def _flat_reduction_region():
    x = Buffer("in0", (4, 6, 5), (30, 5, 1), F32)
    out = Buffer("out", (4, 6), (6, 1), F32)
    red = Reduce(
        "red",
        Op.SUM,
        Axis("i2", 5, kind="reduction"),
        Load(x, Index((("i0", 30), ("i1", 5), ("i2", 1)))),
        F32,
        F32,
    )
    leaf = (
        red,
        Let(
            "e",
            Elem(Op.MUL, (Ref("red"), Const(2.0, F32)), F32),
        ),
        Store(out, Index((("i0", 6), ("i1", 1))), Ref("e")),
    )
    body = (For(Axis("i0", 4), (For(Axis("i1", 6), leaf),)),)
    return Region("reduction", buffers=(out, x), body=body)


def _flat_batched_matmul_region():
    a = Buffer("a", (2, 4, 3), (12, 3, 1), F32)
    b = Buffer("b", (2, 3, 5), (15, 5, 1), F32)
    c = Buffer("c", (2, 4, 5), (20, 5, 1), F32)
    stage = Matmul(
        a,
        b,
        c,
        4,
        5,
        3,
        Index((("b0", 12),)),
        Index((("b0", 15),)),
        Index((("b0", 20),)),
        (3, 1),
        (5, 1),
        (5, 1),
        F32,
    )
    return Region(
        "matmul",
        buffers=(c, a, b),
        body=(For(Axis("b0", 2, kind="parallel"), (stage,)),),
    )


@pytest.mark.skipif(
    platform.system() != "Darwin", reason="GCD threading is Darwin-only"
)
@pytest.mark.parametrize("kind", ["elementwise", "reduction"])
def test_flat_region_threading_matches_serial_and_threads(monkeypatch, kind):
    if kind == "elementwise":
        region = _flat_elementwise_region()
        x = [float(i % 7) for i in range(4 * 6 * 8)]
        expected_in = x
        want_out = [v + 1.0 for v in expected_in]
        out_shape = (4, 6, 8)
    else:
        region = _flat_reduction_region()
        x = [float((i % 5) - 2) for i in range(4 * 6 * 5)]
        want_out = []
        for r in range(4):
            for c in range(6):
                base = (r * 6 + c) * 5
                want_out.append(sum(x[base : base + 5]) * 2.0)
        out_shape = (4, 6)
    inputs = {"in0": x, "out": [0.0] * region.buffers[0].numel}
    monkeypatch.setenv("MU_THREADS", "1")
    serial, serial_src = _run(region, inputs, "tuned")
    assert "dispatch_apply_f" not in serial_src
    monkeypatch.setenv("MU_THREADS", "4")
    monkeypatch.setenv("MU_THREAD_MIN_ELEMS", "1")
    threaded, threaded_src = _run(region, inputs, "tuned")
    assert "dispatch_apply_f(4," in threaded_src
    assert threaded == serial
    assert serial["out"] == pytest.approx(want_out)
    assert len(serial["out"]) == int(np.prod(out_shape))


@pytest.mark.skipif(
    platform.system() != "Darwin", reason="GCD threading is Darwin-only"
)
def test_matmul_row_split_threading_matches_serial(monkeypatch):
    rng = np.random.default_rng(11)
    m, n, k = 16, 8, 12
    region = _matmul_region(m, n, k, (k, 1), (n, 1), (n, 1))
    a = rng.standard_normal((m, k)).astype(np.float32)
    b = rng.standard_normal((k, n)).astype(np.float32)
    c = rng.standard_normal((m, n)).astype(np.float32)
    inputs = {
        "a": a.reshape(-1).tolist(),
        "b": b.reshape(-1).tolist(),
        "c": c.reshape(-1).tolist(),
    }
    monkeypatch.setenv("MU_THREADS", "1")
    serial, serial_src = _run(region, inputs, "tuned")
    assert "dispatch_apply_f" not in serial_src
    monkeypatch.setenv("MU_THREADS", "2")
    monkeypatch.setenv("MU_THREAD_MIN_WORK", "1")
    threaded, threaded_src = _run(region, inputs, "tuned")
    assert "dispatch_apply_f(2," in threaded_src
    assert threaded == serial
    want = c.astype(np.float64) + a.astype(np.float64) @ b.astype(np.float64)
    assert np.allclose(
        np.asarray(serial["c"]).reshape(m, n), want, rtol=1e-4, atol=1e-5
    )


@pytest.mark.skipif(
    platform.system() != "Darwin", reason="GCD threading is Darwin-only"
)
def test_batched_matmul_parallel_axis_threads_and_matches_serial(monkeypatch):
    rng = np.random.default_rng(12)
    region = _flat_batched_matmul_region()
    a = rng.standard_normal((2, 4, 3)).astype(np.float32)
    b = rng.standard_normal((2, 3, 5)).astype(np.float32)
    c = rng.standard_normal((2, 4, 5)).astype(np.float32)
    inputs = {
        "a": a.reshape(-1).tolist(),
        "b": b.reshape(-1).tolist(),
        "c": c.reshape(-1).tolist(),
    }
    monkeypatch.setenv("MU_THREADS", "1")
    serial, serial_src = _run(region, inputs, "tuned")
    assert "dispatch_apply_f" not in serial_src
    monkeypatch.setenv("MU_THREADS", "2")
    monkeypatch.setenv("MU_THREAD_MIN_WORK", "1")
    threaded, threaded_src = _run(region, inputs, "tuned")
    assert "dispatch_apply_f(2," in threaded_src
    assert threaded == serial
    want = c.astype(np.float64) + np.einsum("bij,bjk->bik", a, b)
    assert np.allclose(
        np.asarray(serial["c"]).reshape(2, 4, 5), want, rtol=1e-4, atol=1e-5
    )


@pytest.mark.skipif(
    platform.system() != "Darwin", reason="GCD threading is Darwin-only"
)
def test_lower_region_cache_respects_thread_env(monkeypatch):
    region = _flat_batched_matmul_region()
    monkeypatch.setenv("MU_THREADS", "1")
    serial = lower_region(region, matmul_schedule="tuned")
    assert "dispatch_apply_f" not in serial
    monkeypatch.setenv("MU_THREADS", "2")
    monkeypatch.setenv("MU_THREAD_MIN_WORK", "1")
    threaded = lower_region(region, matmul_schedule="tuned")
    assert "dispatch_apply_f(2," in threaded
    assert threaded != serial
    # Same immutable content and knobs reuse the cached source.
    assert lower_region(region, matmul_schedule="tuned") == threaded
    monkeypatch.setenv("MU_THREADS", "1")
    assert lower_region(region, matmul_schedule="tuned") == serial


@pytest.mark.skipif(
    platform.system() != "Darwin", reason="GCD threading is Darwin-only"
)
def test_batched_matmul_thread_threshold_uses_total_work(monkeypatch):
    region = _flat_batched_matmul_region()
    # 2 batch tasks * 4 * 5 * 3 = 120 MACs total; per-batch work is 60.
    monkeypatch.setenv("MU_THREADS", "2")
    monkeypatch.setenv("MU_THREAD_MIN_WORK", "100")
    assert "dispatch_apply_f" in lower_region(region, matmul_schedule="tuned")
    monkeypatch.setenv("MU_THREAD_MIN_WORK", "121")
    assert "dispatch_apply_f" not in lower_region(region, matmul_schedule="tuned")


def test_matmul_schedule_dispatch_selects_by_buffer_space():
    global_region = _matmul_region(8, 4, 12, (12, 1), (4, 1), (4, 1))
    global_src = lower_region(global_region, matmul_schedule="tuned")
    assert "mu_mm_tile" in global_src
    assert "mu_mm_nc" in global_src

    a = Buffer("a", (4, 8), (8, 1), F32)
    b = Buffer("b", (8, 4), (4, 1), F32)
    c = Buffer("c", (4, 4), (4, 1), F32, space="scratchpad")
    stage = Matmul(
        a,
        b,
        c,
        4,
        4,
        8,
        Index(),
        Index(),
        Index(),
        (8, 1),
        (4, 1),
        (4, 1),
        F32,
    )
    scratch_region = Region("shared", buffers=(a, b), scratch=(c,), body=(stage,))
    scratch_src = lower_region(scratch_region, matmul_schedule="tuned")
    assert "mu_mm_tile" not in scratch_src
    assert "mu_mm_acc00" in scratch_src
