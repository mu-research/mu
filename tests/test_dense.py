"""Phase 8b: dense tensor construction from raw bytes (no Python lists)."""

import struct

import numpy as np
import pytest

from mu.dim import Var
from mu.dtype import dtypes
from mu.executor.executor import Executor
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor


def pack(values, dtype):
    fmt = dtype.struct_format
    if fmt is None:  # bfloat16 truncates via float32
        out = bytearray()
        for v in values:
            out += struct.pack("<f", float(v))[2:]
        return bytes(out)
    if not values:
        return b""
    return struct.pack(f"<{len(values)}{fmt}", *values)


CASES = [
    (dtypes.bool, [True, False, True]),
    (dtypes.int8, [-128, 0, 127]),
    (dtypes.int16, [-32768, 0, 32767]),
    (dtypes.int32, [-(2**31), 0, 2**31 - 1]),
    (dtypes.int64, [-(2**63), 0, 2**63 - 1]),
    (dtypes.float16, [0.5, -1.25, 3.0]),
    (dtypes.float32, [0.5, -1.25, 3.0]),
    (dtypes.float64, [0.5, -1.25, 3.0]),
]


@pytest.mark.parametrize("dtype,values", CASES)
def test_from_bytes_roundtrip(dtype, values):
    t = Tensor.from_bytes(pack(values, dtype), (len(values),), dtype)
    assert t.shape == (len(values),)
    assert t.dtype is dtype
    assert t.data == pytest.approx(values)


@pytest.mark.parametrize(
    "dtype,values",
    [
        (dtypes.int32, [1, 2, 3, 4, 5, 6]),
        (dtypes.float32, [1.5, -2.5, 0.0, 4.25]),
    ],
)
def test_from_bytes_end_to_end(dtype, values):
    n = len(values) // 2
    a = Tensor.from_bytes(pack(values[:n], dtype), (n,), dtype)
    b = Tensor.from_bytes(pack(values[n:], dtype), (n,), dtype)
    out = Executor(Stitch((a + b * a).node)).run()
    expected = np.asarray(values[:n], dtype=np.float64) + np.asarray(
        values[n:], dtype=np.float64
    ) * np.asarray(values[:n], dtype=np.float64)
    got = np.asarray(out.data, dtype=np.float64)
    assert np.allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_from_bytes_accepts_all_bytes_like():
    raw = pack([1.0, 2.0], dtypes.float32)
    for data in (bytes(raw), bytearray(raw), memoryview(raw)):
        t = Tensor.from_bytes(data, (2,), dtypes.float32)
        assert t.data == pytest.approx([1.0, 2.0])


def test_from_bytes_scalar_and_empty():
    t = Tensor.from_bytes(pack([3.25], dtypes.float32), (), dtypes.float32)
    assert t.shape == ()
    assert t.data == pytest.approx([3.25])
    e = Tensor.from_bytes(b"", (0,), dtypes.float32)
    assert e.shape == (0,)
    assert e.data == []


def test_from_bytes_no_copies_of_python_floats():
    raw = pack([1.0, 2.0, 3.0, 4.0], dtypes.float32)
    t = Tensor.from_bytes(raw, (2, 2), dtypes.float32)
    assert isinstance(t.buffer.data, bytearray)
    assert t.buffer.nbytes == 16
    v = t.permute(1, 0)
    out = Executor(Stitch(v.node)).run()
    assert out.buffer.base is t.buffer  # zero-copy view over the dense buffer
    assert list(out.data) == [1.0, 3.0, 2.0, 4.0]


def test_from_bytes_rejects_bad_length():
    with pytest.raises(ValueError, match="do not fill"):
        Tensor.from_bytes(b"\x00\x01\x02", (1,), dtypes.int32)


def test_from_bytes_requires_dtype():
    with pytest.raises(TypeError, match="explicit dtype"):
        Tensor.from_bytes(b"\x00\x00\x80\x3f", (1,), None)


def test_from_bytes_rejects_lists():
    with pytest.raises(TypeError, match="bytes-like"):
        Tensor.from_bytes([1.0, 2.0], (2,), dtypes.float32)


def test_from_bytes_rejects_symbolic_dims():
    with pytest.raises(TypeError, match="concrete int"):
        Tensor.from_bytes(pack([1.0], dtypes.float32), (Var("B"),), dtypes.float32)


def test_from_bytes_matches_numpy_oracle():
    rng = np.random.default_rng(0)
    arr = rng.standard_normal((4, 8)).astype(np.float32)
    a = Tensor.from_bytes(arr.tobytes(), arr.shape, dtypes.float32)
    b = Tensor.from_bytes((2.0 * arr).tobytes(), arr.shape, dtypes.float32)
    out = Executor(Stitch((a + b).node)).run()
    assert np.allclose(np.asarray(out.data).reshape(arr.shape), 3.0 * arr, rtol=1e-5)
