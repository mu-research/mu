"""Half-precision dtype helpers, weak scalars, Op.CAST, and C/Metal lowering."""

from __future__ import annotations

import hashlib
import math
import struct

import numpy as np
import pytest

from mu import CompiledDecode, Tensor, inference_mode
from mu.backends import get_backend
from mu.backends.c.region import lower_region as lower_c
from mu.backends.metal import MetalBackend
from mu.backends.metal.lower import lower_region as lower_metal
from mu.device.metal import has_metal
from mu.dtype import (
    bf16_bits_to_f32,
    dtypes,
    f16_bits_to_f32,
    f32_to_bf16_bits,
    f32_to_f16_bits,
    least_upper_dtype,
    upper_dtypes,
)
from mu.executor import Executor, UnsupportedKernel
from mu.region_groups import build_region, copy_region
from mu.scheduler import Scheduler
from mu.storage import Buffer
from mu.stitch import Op, Stitch


def test_f16_bits_edges_and_all_patterns():
    bad = 0
    for h in range(65536):
        expected = struct.unpack("<e", struct.pack("<H", h))[0]
        got = f16_bits_to_f32(h)
        if math.isnan(expected):
            assert math.isnan(got)
        else:
            assert struct.pack("<f", got) == struct.pack("<f", expected)
            if math.copysign(1.0, got) != math.copysign(1.0, expected):
                bad += 1
    assert bad == 0

    for h in range(65536):
        val = f16_bits_to_f32(h)
        if math.isnan(val):
            continue
        assert f32_to_f16_bits(val) == h

    assert f32_to_f16_bits(65520.0) == 0x7C00
    assert f32_to_f16_bits(-1e10) == 0xFC00
    assert f32_to_f16_bits(1e40) == 0x7C00
    assert f32_to_f16_bits(float("inf")) == 0x7C00
    assert f32_to_f16_bits(float("-inf")) == 0xFC00
    assert f32_to_f16_bits(0.0) == 0x0000
    assert f32_to_f16_bits(-0.0) == 0x8000
    assert f32_to_f16_bits(float("nan")) & 0x7FFF > 0x7C00
    assert f32_to_f16_bits(2.0**-24) == 0x0001
    assert f32_to_f16_bits(2.0**-25) == 0x0000
    assert f32_to_f16_bits(3.0 * 2.0**-25) == 0x0002


def test_bf16_bits_edges_and_all_patterns():
    for h in range(65536):
        val = bf16_bits_to_f32(h)
        if math.isnan(val):
            assert math.isnan(val)
            continue
        assert struct.pack("<f", val) == struct.pack("<I", h << 16)
        assert f32_to_bf16_bits(val) == h

    assert f32_to_bf16_bits(1.0) == 0x3F80
    assert f32_to_bf16_bits(-2.0) == 0xC000
    assert f32_to_bf16_bits(0.0) == 0x0000
    assert f32_to_bf16_bits(-0.0) == 0x8000
    assert f32_to_bf16_bits(float("inf")) == 0x7F80
    assert f32_to_bf16_bits(float("-inf")) == 0xFF80
    assert f32_to_bf16_bits(float("nan")) & 0x7F80 == 0x7F80
    assert f32_to_bf16_bits(float("nan")) & 0x007F != 0
    # RNE ties to even and overflow saturation.
    assert f32_to_bf16_bits(1.00390625) == 0x3F80
    assert f32_to_bf16_bits(1.01171875) == 0x3F82
    assert f32_to_bf16_bits(1e39) == 0x7F80
    assert f32_to_bf16_bits(-1e39) == 0xFF80
    # Subnormal and normal boundary.
    assert bf16_bits_to_f32(0x0001) == pytest.approx(2.0**-133)
    assert f32_to_bf16_bits(2.0**-133) == 0x0001


def test_promotion_lattice_and_buffer_half_roundtrip():
    assert least_upper_dtype(dtypes.float16, dtypes.bfloat16) is dtypes.float32
    assert dtypes.bfloat16 not in upper_dtypes(dtypes.float16)
    assert least_upper_dtype(dtypes.float16, dtypes.float32) is dtypes.float32
    assert least_upper_dtype(dtypes.bfloat16, dtypes.float32) is dtypes.float32

    f16 = Buffer([0.5, -1.25, 3.0, 2.0**-24], dtypes.float16)
    assert f16.nbytes == 8
    assert f16.to_list() == pytest.approx([0.5, -1.25, 3.0, 2.0**-24])
    bf = Buffer([1.0, 2.5, 1.01171875], dtypes.bfloat16)
    assert bf.nbytes == 6
    assert bf.to_list() == [1.0, 2.5, 1.015625]
    assert Buffer.from_values([1.01171875], dtypes.bfloat16).to_list() == [1.015625]
    assert math.isinf(Buffer([1e10], dtypes.float16).to_list()[0])
    t = Tensor.from_bytes(
        Buffer([1.01171875], dtypes.bfloat16).data, (1,), dtypes.bfloat16
    )
    assert t.dtype is dtypes.bfloat16
    assert t.data == [1.015625]


def test_weak_python_scalars_across_binary_ops():
    for dtype in (
        dtypes.float16,
        dtypes.bfloat16,
        dtypes.float32,
        dtypes.float64,
    ):
        x = Tensor([-2, -1, 1, 2], dtype=dtype)
        for expr in (
            x + 2,
            2 + x,
            x - 1,
            1 - x,
            x * 2.0,
            2.0 * x,
            x / 2,
            2 / x,
        ):
            assert expr.dtype is dtype
        assert x.mean().dtype is dtype
        assert x.eq(1).dtype is dtypes.bool

    assert Tensor(1.0).dtype is dtypes.float32
    int_t = Tensor([1, 2, 3])
    float_t = Tensor([0.5, 1.5, 2.5])
    assert (int_t + float_t).dtype is dtypes.float32
    assert (int_t + 1.5).dtype is dtypes.float32
    assert (int_t * 0.5).dtype is dtypes.float32

    half = Tensor([1.0, 2.0], dtype=dtypes.float16)
    out = half + 1.0
    out.realize(backend="interp")
    assert out.dtype is dtypes.float16
    assert out.buffer.dtype is dtypes.float16
    assert out.data == pytest.approx([2.0, 3.0])
    assert (half + 1.0).dtype is dtypes.float16

    mean_out = Tensor([1.0, 2.0], dtype=dtypes.bfloat16).mean()
    mean_out.realize(backend="interp")
    assert mean_out.dtype is dtypes.bfloat16
    assert mean_out.data == pytest.approx([1.5])


def test_cast_matrix_node_shape_and_dtype_preservation():
    x = Tensor([1.0, -2.5, 3.25])
    assert x.cast(dtypes.float32) is x
    y = x.cast(dtypes.float16)
    assert y.dtype is dtypes.float16
    assert y.shape == x.shape
    assert y.node.op.name == "CAST"
    assert y.node.arg is dtypes.float16
    y.realize(backend="interp")
    assert y.buffer.dtype is dtypes.float16
    assert np.asarray(y.data, dtype=np.float32) == pytest.approx(
        np.asarray(
            Buffer([1.0, -2.5, 3.25], dtypes.float16).to_list(), dtype=np.float32
        )
    )
    back = y.cast(dtypes.float32)
    back.realize(backend="interp")
    assert back.dtype is dtypes.float32
    assert back.data == pytest.approx(y.data)

    ints = Tensor([1, -2, 3], dtype=dtypes.int32)
    for target in (dtypes.float16, dtypes.bfloat16, dtypes.float32):
        casted = ints.cast(target)
        assert casted.dtype is target
        casted.realize(backend="interp")
        assert casted.buffer.dtype is target
        assert casted.data == pytest.approx([1.0, -2.0, 3.0])
    for bad in (dtypes.bool, dtypes.int8, dtypes.int64):
        with pytest.raises(TypeError):
            ints.cast(bad)
    with pytest.raises(TypeError):
        x.cast(dtypes.int32)
    with pytest.raises(TypeError):
        x.cast("float16")
    half = Tensor([1.0], dtype=dtypes.float16)
    for bad in (dtypes.bool, dtypes.int8, dtypes.int16, dtypes.int32, dtypes.int64):
        with pytest.raises(TypeError):
            half.cast(bad)

    fused = (x.cast(dtypes.float16) + 1.0).cast(dtypes.float32)
    st = Stitch(fused.node)
    groups = Scheduler(st).schedule()
    ex = Executor(st)
    got = ex.run_candidates(groups, backend="interp")
    expected = np.asarray(
        Buffer([1.0, -2.5, 3.25], dtypes.float16).to_list(), dtype=np.float32
    )
    expected = np.asarray(
        Buffer((expected + 1.0).tolist(), dtypes.float16).to_list(), dtype=np.float32
    )
    assert np.asarray(got.buffer.to_list(), dtype=np.float32) == pytest.approx(expected)


def test_cast_autograd_rules():
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = x.cast(dtypes.float16)
    assert y.requires_grad is True
    y.sum().backward()
    assert x.grad is not None
    assert x.grad.dtype is dtypes.float32
    assert x.grad.tolist() == pytest.approx([1.0, 1.0])

    ints = Tensor([1, 2], dtype=dtypes.int32)
    allowed = ints.cast(dtypes.float16)
    assert allowed.requires_grad is False
    ints.requires_grad_(True)
    with pytest.raises(RuntimeError, match="grad"):
        ints.cast(dtypes.float16)
    from mu import no_grad

    with no_grad():
        assert ints.cast(dtypes.float16).requires_grad is False
        assert x.cast(dtypes.float16).requires_grad is False


_HALF_DTYPES = (dtypes.float16, dtypes.bfloat16)
_TOL = {
    dtypes.float16: (1e-3, 1e-3),
    dtypes.bfloat16: (2e-2, 2e-2),
}


def _require_backend(backend, dtype):
    if backend != "metal":
        return
    if not has_metal():
        pytest.skip("Metal device/runtime unavailable")
    if dtype is dtypes.bfloat16:
        mb = MetalBackend()
        if not mb.supports_bfloat16:
            pytest.skip("Metal bfloat16 unsupported on this host")


def _run_backend(root, backend):
    stitch = Stitch(root.node)
    groups = Scheduler(stitch, backend=backend).schedule()
    ex = Executor(stitch, backend=get_backend(backend))
    out = ex.run_candidates(groups, backend=backend)
    return out, ex


def _grid(shape, seed, scale=8):
    rng = np.random.default_rng(seed)
    return (rng.integers(-scale, scale + 1, size=shape) / 16.0).astype(np.float32)


@pytest.mark.parametrize("backend", ["c", "metal"])
@pytest.mark.parametrize("dtype", _HALF_DTYPES, ids=["fp16", "bf16"])
def test_half_backend_elementwise_matmul_reduction_parity(backend, dtype):
    _require_backend(backend, dtype)
    rtol, atol = _TOL[dtype]

    a_np = _grid((2, 4), 10)
    b_np = _grid((2, 4), 11)
    c_np = _grid((2, 4), 12)
    d_np = _grid((2, 4), 13)
    d_np = np.where(d_np == 0.0, 0.5, d_np)
    a = Tensor(a_np.tolist(), dtype=dtype)
    b = Tensor(b_np.tolist(), dtype=dtype)
    c = Tensor(c_np.tolist(), dtype=dtype)
    d = Tensor(d_np.tolist(), dtype=dtype)
    out, ex = _run_backend((a * b + c) / d, backend)
    assert out.dtype is dtype
    assert out.buffer.nbytes == a_np.size * 2
    assert np.allclose(
        np.asarray(out.data, dtype=np.float64),
        ((a_np * b_np + c_np) / d_np).ravel(),
        rtol=rtol,
        atol=atol,
    )
    assert ex.interp_nodes == 0
    assert ex.metal_fallbacks == 0
    assert set(ex.stats) == {
        "launches",
        "c_launches",
        "bytes_read",
        "bytes_written",
        "allocs",
    }
    if backend == "metal":
        assert ex.metal_launches >= 1 and ex.staging_copies == 0
    else:
        assert ex.stats["c_launches"] >= 1

    m_np = _grid((4, 8), 14)
    n_np = _grid((8, 3), 15)
    m = Tensor(m_np.tolist(), dtype=dtype)
    n = Tensor(n_np.tolist(), dtype=dtype)
    mm, ex = _run_backend(m.matmul(n), backend)
    assert mm.dtype is dtype and mm.buffer.nbytes == 4 * 3 * 2
    assert np.allclose(
        np.asarray(mm.data, dtype=np.float64),
        (m_np @ n_np).ravel(),
        rtol=rtol,
        atol=atol,
    )
    assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0

    r_np = _grid((3, 5), 16)
    r = Tensor(r_np.tolist(), dtype=dtype)
    for t, want in (
        (r.sum(dim=1), r_np.sum(axis=1)),
        (r.max(dim=1), r_np.max(axis=1)),
        (r.sum(), np.array([r_np.sum()])),
    ):
        got, ex = _run_backend(t, backend)
        assert got.dtype is dtype
        assert np.allclose(
            np.asarray(got.data, dtype=np.float64),
            want.ravel(),
            rtol=rtol,
            atol=atol,
        )
        assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0


_CAST_VALUES = [
    1.0,
    1.0009765625,
    1.001953125,
    2.0**-24,
    2.0**-25,
    3.0 * 2.0**-25,
    65520.0,
    -1.5,
    0.0,
    -0.0,
]


@pytest.mark.parametrize("backend", ["c", "metal"])
@pytest.mark.parametrize("dtype", _HALF_DTYPES, ids=["fp16", "bf16"])
def test_half_backend_cast_roundtrip_and_fused_quantization(backend, dtype):
    _require_backend(backend, dtype)
    expected = Buffer(_CAST_VALUES, dtype)
    x = Tensor(_CAST_VALUES)
    casted = x.cast(dtype)
    out, ex = _run_backend(casted, backend)
    assert out.dtype is dtype
    assert bytes(out.buffer.data) == bytes(expected.data)
    assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0

    fused, ex = _run_backend((x.cast(dtype) + 0.0).cast(dtypes.float32), backend)
    assert fused.dtype is dtypes.float32
    assert np.array_equal(
        np.asarray(fused.data, dtype=np.float32),
        np.asarray(expected.to_list(), dtype=np.float32),
    )
    assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0


def _raw_words(dtype, count):
    nan_bits = 0x7E01 if dtype is dtypes.float16 else 0x7FC1
    base = [0x8000, 0x0001, nan_bits, 0x3C00, 0xFC00, 0x0000, 0x3C00, 0x4000]
    return [base[i % len(base)] for i in range(count)]


def _raw_bytes(words):
    return b"".join(struct.pack("<H", w & 0xFFFF) for w in words)


@pytest.mark.parametrize("backend", ["c", "metal"])
@pytest.mark.parametrize("dtype", _HALF_DTYPES, ids=["fp16", "bf16"])
def test_half_gather_pad_slice_write_preserve_raw_bits(backend, dtype):
    _require_backend(backend, dtype)

    table_words = _raw_words(dtype, 10)
    table = Tensor.from_bytes(_raw_bytes(table_words), (5, 2), dtype)
    ids = Tensor([3, 0, 2], dtype=dtypes.int32)
    got, ex = _run_backend(table.gather(ids), backend)
    want_words = [table_words[i * 2 + j] for i in (3, 0, 2) for j in range(2)]
    assert bytes(got.buffer.data) == _raw_bytes(want_words)
    assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0

    x_words = _raw_words(dtype, 4)
    x = Tensor.from_bytes(_raw_bytes(x_words), (2, 2), dtype)
    got, ex = _run_backend(x.pad(0, 1, 5), backend)
    assert bytes(got.buffer.data) == _raw_bytes([0, 0] + x_words + [0, 0, 0, 0])
    assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0

    src_words = _raw_words(dtype, 2)
    src = Tensor.from_bytes(_raw_bytes(src_words), (1, 2), dtype)
    state = Tensor.zeros((2, 2), dtype=dtype, backend=backend)
    with inference_mode():
        written = state.slice_write(src, 0, 1)
        root = written.sum()
    _out, ex = _run_backend(root, backend)
    assert bytes(state.buffer.data) == _raw_bytes([0, 0] + src_words)
    assert ex.interp_nodes == 0 and ex.metal_fallbacks == 0


def _region_for(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = {}
    for n in stitch.topo_sort():
        if n.op in (Op.INPUT, Op.CONST):
            values[n] = ex._execute_node(n, values)
    compute = [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]
    return build_region(compute, t.node, lambda n: ex._resolve_for_kernel(n, values))


def test_fp32_static_source_hashes_unchanged():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    state = Tensor.zeros((2, 2))
    with inference_mode():
        write = state.slice_write(a, 0, 0)
    regions = {
        "elem": _region_for(a * b + a),
        "matmul": _region_for(a.matmul(b)),
        "gather": _region_for(
            Tensor([[1.0, 2.0], [3.0, 4.0]]).gather(Tensor([1, 0], dtype=dtypes.int32))
        ),
        "pad": _region_for(a.pad(0, 1, 4)),
        "copy": copy_region((2, 2), (1, 2), 0, dtypes.float32),
        "slice": _region_for(write),
    }
    c_hashes = {
        "elem": "26ba83e79b94a09ab6f948f96f7668790e8ea589734063f6951b6b0242905419",
        "matmul": "7fab1c994c418d3bc30942f549a54b6f7f2baf520f1715a8a141209b439f6bcf",
        "gather": "d42e217db07cacb43735def9f391323570928dfdd5d9fe873f61f70b8d026dbd",
        "pad": "2f4c0624aaa3755f002a41343bb66babf1c37fbfe625d2a67b3e8bee87eeb072",
        "copy": "a17f68ec19cf49e0324a2f2747f955ff82108f8c4c9d7dee88833a0a080a0487",
        "slice": "2c40513e72fa78e5650fdedeb4927fcc66e8158c096748f859a53ed65439db78",
    }
    m_hashes = {
        "elem": "2756f1cafb3f81f815823181470d759857275efff42cbbb84930a95783ac29e5",
        "matmul": "696c744a58b03d12c749cf20bfc1d9e22fa2739596bf5ae83cc4187ec3c4f73c",
        "gather": "db8089ae3850e2a068d6e8902cb3f396b32cac095fe88966002e3b4088e89dbd",
        "pad": "f3b1d5e9227282bc6a56348603bdc9fca28b182e18e7637222afe6ba81ee157d",
        "copy": "0c34796ea6c16486217f1ef4b33af1e081a6b7ec13886e2dff33a10926fcb317",
        "slice": "e5d2a0e72165e67ae14ed2adfbae66eea1c5ab66e16694903f83fc8d5eee0b1f",
    }
    for name, region in regions.items():
        assert hashlib.sha256(lower_c(region).encode()).hexdigest() == c_hashes[name]
        assert (
            hashlib.sha256(lower_metal(region).source.encode()).hexdigest()
            == m_hashes[name]
        )


def test_metal_bfloat16_unsupported_policy(monkeypatch):
    backend = MetalBackend()
    backend._supports_bfloat16 = False
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtypes.bfloat16)
    root = x * x + x
    stitch = Stitch(root.node)
    groups = Scheduler(stitch, backend="metal").schedule()
    ex = Executor(stitch, backend=backend)
    out = ex.run_candidates(groups, backend="metal")
    assert out.dtype is dtypes.bfloat16
    assert out.data == pytest.approx([2.0, 6.0, 12.0, 20.0])
    assert ex.metal_launches == 0 and ex.metal_fallbacks >= 1
    assert ex.interp_nodes > 0 and ex.stats["c_launches"] == 0

    with pytest.raises(UnsupportedKernel):
        Executor(stitch, backend=backend).capture(groups)

    global_backend = get_backend("metal")
    monkeypatch.setattr(global_backend, "_supports_bfloat16", False)
    with pytest.raises(RuntimeError, match="bfloat16"):
        Tensor.zeros((2,), dtype=dtypes.bfloat16, backend="metal")

    if has_metal():

        class _FakeCache:
            max_seq_len = 8
            seq_len = 0

            def advance(self, n):
                self.seq_len += n

        class _FakeModel:
            vocab_size = 8

            def __call__(self, ids, cache=None, pos=None):
                return ids.cast(dtypes.bfloat16)

        with pytest.raises(UnsupportedKernel):
            CompiledDecode(_FakeModel(), _FakeCache(), batch_size=1, backend="metal")
