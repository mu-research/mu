"""Half-precision dtype helpers, weak scalars, Op.CAST, and Buffer basics (Slice 1)."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from mu import Tensor
from mu.dtype import (
    bf16_bits_to_f32,
    dtypes,
    f16_bits_to_f32,
    f32_to_bf16_bits,
    f32_to_f16_bits,
    least_upper_dtype,
    upper_dtypes,
)
from mu.executor import Executor
from mu.scheduler import Scheduler
from mu.storage import Buffer
from mu.stitch import Stitch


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
