"""Metal Spike Step 1a acceptance gates (G1-G5)."""

from __future__ import annotations

import ctypes
import gc
import os
import struct

import numpy as np
import pytest

from mu import Tensor
from mu.backends.metal import MetalBackend
from mu.backends.metal.lower import supports_region
from mu.dtype import dtypes
from mu.executor.interpreter import Executor
from mu.region_builders import layernorm_region
from mu.region_ir import (
    Axis,
    Buffer as RegionBuffer,
    For,
    Index,
    Load,
    Reduce,
    Ref,
    Region,
    Store,
)
from mu.scheduler import Scheduler
from mu.stitch import Node, Op, Stitch
from mu.storage import Buffer

from mu.device.metal import MetalCompiler, has_metal, metal_compiler, metal_limits

_REQUIRE_METAL = os.environ.get("MU_REQUIRE_METAL") == "1"
_METAL = has_metal()
if not _METAL and _REQUIRE_METAL:
    raise RuntimeError("MU_REQUIRE_METAL=1 but no Metal device/runtime is available")
pytestmark = pytest.mark.skipif(not _METAL, reason="Metal device/runtime unavailable")


def _run(t: Tensor, backend: str = "metal"):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch, backend=backend).schedule()
    ex = Executor(stitch, backend=backend)
    out = ex.run_candidates(groups, backend=backend)
    return out, ex, groups


def _to_np(handle_or_buf, shape):
    if hasattr(handle_or_buf, "buffer"):
        data = handle_or_buf.buffer.to_list()
    else:
        data = handle_or_buf.to_list()
    return np.asarray(data, dtype=np.float64).reshape(shape)


def test_metal_g1_device_extension_and_cache():
    assert _METAL
    path = MetalCompiler.artifact_path()
    assert path.exists()
    module = metal_compiler().load()
    assert module.available()
    info = metal_limits()
    assert info["max_threadgroup_memory_length"] > 0
    assert info["recommended_max_working_set_size"] > 0
    c = MetalCompiler()
    assert c.load() is module
    assert c.cache_hits >= 1
    import subprocess
    import sys

    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from mu.device.metal import MetalCompiler; "
            "c = MetalCompiler(); c.load(); print(c.cache_hits)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert int(out.stdout.strip()) >= 1


def test_metal_g2_zero_copy_buffer_lifetime_and_slice():
    backend = MetalBackend()
    buf = backend.alloc_buffer(16, dtypes.float32)
    assert buf._metal_backed_storage
    buf.data[:] = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    assert buf.to_list() == pytest.approx([1.0, 2.0, 3.0, 4.0])
    addr = ctypes.addressof((ctypes.c_char * 16).from_buffer(buf.data))
    assert addr == buf._metal_contents_addr() + buf.byte_offset
    sl = buf.slice(8, offset=4)
    assert sl.byte_offset == 4
    assert sl.to_list() == pytest.approx([2.0, 3.0])
    view = sl.data[:]
    del sl, buf
    gc.collect()
    assert bytes(view[:4]) == struct.pack("<f", 2.0)
    # Zero-length Metal buffers never call newBufferWithLength:0.
    zero = backend.alloc_buffer(0, dtypes.float32)
    assert zero.nbytes == 0 and zero._metal_backed_storage
    assert len(memoryview(zero.data)) == 0
    assert zero.slice(0).nbytes == 0
    # CPU buffers keep bytearray data untouched; slice still works.
    cpu = Buffer([1.0, 2.0], dtypes.float32)
    assert isinstance(cpu.data, bytearray)
    assert cpu.slice(4, offset=4).to_list() == pytest.approx([2.0])


def _fake_region_reduce(op):
    x = RegionBuffer("x", (8, 64), (64, 1), dtypes.float32)
    out = RegionBuffer("out", (8,), (1,), dtypes.float32)
    red_axis = Axis("i1", 64, kind="reduction")
    red = Reduce(
        "r",
        op,
        red_axis,
        Load(x, Index((("i0", 64), ("i1", 1)))),
        dtypes.float32,
        dtypes.float32,
    )
    return Region(
        "reduction",
        buffers=(out, x),
        body=(For(Axis("i0", 8), (red, Store(out, Index((("i0", 1),)), Ref("r")))),),
    )


def test_metal_g3_generic_region_parity():
    rng = np.random.default_rng(31)
    a_np = rng.standard_normal((2, 16, 32)).astype(np.float32)
    b_np = rng.standard_normal((2, 16, 32)).astype(np.float32)
    a, b = Tensor(a_np.tolist()), Tensor(b_np.tolist())
    t = (a * b + 2.0).exp()
    got, ex, _ = _run(t)
    ref = Executor(Stitch(t.node)).run()
    assert np.allclose(
        _to_np(got, t.shape),
        np.asarray(ref.data).reshape(t.shape),
        rtol=1e-5,
        atol=1e-5,
    )
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0
    assert ex.stats["c_launches"] == 0 and ex.staging_copies == 0
    assert set(ex.stats) == {
        "launches",
        "c_launches",
        "bytes_read",
        "bytes_written",
        "allocs",
    }

    # Float32 reductions (manual Region, because composed float reductions
    # request acc_dtype=float64 and must fall back explicitly in Step 1a).
    backend = MetalBackend()
    x_np = rng.standard_normal((8, 64)).astype(np.float32)
    x_buf = Buffer(x_np.reshape(-1).tolist(), dtypes.float32)
    for op, expected in (
        (Op.SUM, x_np.sum(axis=1, dtype=np.float64)),
        (Op.MAX, x_np.max(axis=1)),
    ):
        region = _fake_region_reduce(op)
        out = backend.compile_region(region).run([x_buf])
        assert np.allclose(
            np.asarray(out.to_list()).reshape(8), expected, rtol=1e-5, atol=1e-5
        )

    # Unary elementwise functions (exp/log/sqrt/tanh) and division.
    u_np = np.abs(rng.standard_normal((3, 16))).astype(np.float32) + 0.5
    u = Tensor(u_np.tolist())
    tu = ((u.log().exp() + u.sqrt()) / u.tanh()).tanh()
    gotu, exu, _ = _run(tu)
    refu = Executor(Stitch(tu.node)).run()
    assert np.allclose(
        _to_np(gotu, tu.shape),
        np.asarray(refu.data).reshape(tu.shape),
        rtol=1e-5,
        atol=1e-5,
    )
    assert exu.metal_fallbacks == 0 and exu.interp_nodes == 0

    # Matmul: 2D, batched, transposed/prologue, and epilogue variants.
    m_np = rng.standard_normal((32, 64)).astype(np.float32)
    n_np = rng.standard_normal((64, 48)).astype(np.float32)
    m, n = Tensor(m_np.tolist()), Tensor(n_np.tolist())
    t = m.matmul(n)
    got, ex, _ = _run(t)
    assert np.allclose(
        _to_np(got, t.shape),
        m_np.astype(np.float64) @ n_np.astype(np.float64),
        rtol=1e-4,
        atol=1e-4,
    )
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0

    q_np = rng.standard_normal((2, 4, 32, 16)).astype(np.float32)
    k_np = rng.standard_normal((2, 4, 32, 16)).astype(np.float32)
    q, k = Tensor(q_np.tolist()), Tensor(k_np.tolist())
    t = (q * 0.5).matmul(k.permute(0, 1, 3, 2))
    got, ex, _ = _run(t)
    want = (q_np.astype(np.float64) * 0.5) @ k_np.astype(np.float64).transpose(
        0, 1, 3, 2
    )
    assert np.allclose(_to_np(got, t.shape), want, rtol=1e-4, atol=1e-4)
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0

    t = (m.matmul(n) + 1.0) * 2.0
    got, ex, _ = _run(t)
    want_epi = (m_np.astype(np.float64) @ n_np.astype(np.float64) + 1.0) * 2.0
    assert np.allclose(_to_np(got, t.shape), want_epi, rtol=1e-4, atol=1e-4)
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0

    # PAD write region (zero-fill + copy). The existing Op.PAD pads one dim.
    p_np = np.arange(32, dtype=np.float32).reshape(4, 8)
    x = Tensor(p_np.tolist())
    node = Node(op=Op.PAD, inputs=[x.node], shape=(6, 8), dtype=x.dtype, arg=(0, 1))
    pad = Tensor(node=node, shape=(6, 8), dtype=x.dtype)
    got, ex, _ = _run(pad)
    want = np.zeros((6, 8), dtype=np.float64)
    want[1:5] = p_np
    assert np.allclose(_to_np(got, pad.shape), want, rtol=0, atol=0)
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0


def test_metal_g4_float64_rejection_and_fallback(monkeypatch):
    backend = MetalBackend()
    backend._ensure_runtime()
    region64 = layernorm_region(4, 128, dtype=dtypes.float64)
    ok, reason = supports_region(region64, metal_limits())
    assert not ok and "float32" in reason
    with pytest.raises(Exception):
        backend.compile_region(region64)

    # Composed float reductions use acc_dtype=float64 and must fall back
    # explicitly to the interpreter, recording counters without metal launches.
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t = (x * 2.0).sum()
    got, ex, _ = _run(t)
    ref = Executor(Stitch(t.node)).run()
    assert np.allclose(_to_np(got, t.shape), np.asarray(ref.data), rtol=1e-4, atol=1e-4)
    assert ex.metal_launches == 0 and ex.metal_fallbacks >= 1 and ex.interp_nodes > 0
    assert ex.stats["c_launches"] == 0

    # Forced threadgroup-limit overflow rejects the region explicitly.
    backend._limits = dict(backend._limits or {})
    backend._limits["max_threadgroup_memory_length"] = 1
    # LayerNorm has no scratch, so use an attention region's scratchpad.
    from mu.region_builders import attention_region

    attn = attention_region(1, 1, 32, 4, query_tile=32, key_tile=32, scale=0.5)
    ok2, reason2 = supports_region(attn, backend._limits)
    assert not ok2 and "threadgroup" in reason2

    # GPU command-buffer errors propagate loudly instead of yielding stale bytes.
    backend2 = MetalBackend()
    region = layernorm_region(2, 128)
    compiled = backend2.compile_region(region)
    module = backend2._module
    old_run = module.run_pipeline

    def boom(*args):
        raise RuntimeError("Metal command buffer failed: injected")

    monkeypatch.setattr(module, "run_pipeline", boom)
    try:
        xbuf = Buffer([0.0] * (2 * 128), dtypes.float32)
        wbuf = Buffer([0.0] * 128, dtypes.float32)
        bbuf = Buffer([0.0] * 128, dtypes.float32)
        with pytest.raises(RuntimeError, match="injected"):
            compiled.run([xbuf, wbuf, bbuf])
    finally:
        monkeypatch.setattr(module, "run_pipeline", old_run)


def test_metal_g5_fused_layernorm_forward(monkeypatch):
    from mu.nn import LayerNorm

    rng = np.random.default_rng(51)
    for shape in ((16, 64, 128), (8, 64, 256)):
        ln = LayerNorm(shape[-1])
        x_np = rng.standard_normal(shape).astype(np.float32)
        x = Tensor(x_np.tolist())
        t = ln(x)
        got, ex, groups = _run(t)
        assert any(getattr(g, "region", None) is not None for g in groups)
        # Compare against the CPU compiled oracle for the threshold shapes.
        cpu_stitch = Stitch(t.node)
        cpu_out = Executor(cpu_stitch, backend="c").run_candidates(
            Scheduler(cpu_stitch, backend="c").schedule(), backend="c"
        )
        got_np = _to_np(got, t.shape)
        want_np = _to_np(cpu_out, t.shape)
        assert np.allclose(got_np, want_np, rtol=1e-4, atol=1e-4)
        assert (
            ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0
        )
        assert ex.staging_copies == 0

    # Forced-policy small LayerNorm compared against the interpreter oracle.
    monkeypatch.setattr("mu.regions.LAYERNORM_MIN_ELEMS", 0)
    monkeypatch.setattr("mu.regions.LAYERNORM_MIN_COLS", 1)
    ln = LayerNorm(128)
    x_np = rng.standard_normal((2, 16, 128)).astype(np.float32)
    t = ln(Tensor(x_np.tolist()))
    got, ex, groups = _run(t)
    ref = Executor(Stitch(t.node)).run()
    assert np.allclose(
        _to_np(got, t.shape),
        np.asarray(ref.data).reshape(t.shape),
        rtol=1e-4,
        atol=1e-4,
    )
    assert ex.metal_launches == 1 and ex.metal_fallbacks == 0 and ex.interp_nodes == 0
