import pytest

from mu.dim import Var
from mu.dtype import dtypes
from mu.storage import (
    Buffer,
    View,
    expand_view,
    materialize,
    narrow_view,
    permute_view,
    reshape_view,
)


def test_buffer_accounting():
    b = Buffer([1, 2, 3, 4], dtypes.int32)
    assert (b.numel, b.nbytes) == (4, 16)
    assert Buffer([1.0], dtypes.float16).nbytes == 2
    assert Buffer([], dtypes.float32).nbytes == 0
    assert isinstance(b.data, bytearray)


@pytest.mark.parametrize(
    "dtype,sample",
    [
        (dtypes.bool, [True, False, True]),
        (dtypes.int8, [-128, 0, 127]),
        (dtypes.int16, [-32768, 0, 32767]),
        (dtypes.int32, [-(2**31), 0, 2**31 - 1]),
        (dtypes.int64, [-(2**63), 0, 2**63 - 1]),
        (dtypes.float16, [0.5, -1.25, 3.0]),
        (dtypes.float32, [0.5, -1.25, 3.0]),
        (dtypes.float64, [0.5, -1.25, 3.0]),
    ],
)
def test_pack_unpack_roundtrip(dtype, sample):
    b = Buffer(sample, dtype)
    assert b.numel == len(sample)
    assert b.nbytes == len(sample) * dtype.itemsize
    got = Buffer(b.data, dtype).to_list()
    assert len(got) == len(sample)
    for g, s in zip(got, sample):
        assert g == pytest.approx(s)


def test_bfloat16_rounds_to_nearest_even_prefix():
    import struct

    b = Buffer([1.0, 2.5, 1.01171875], dtypes.bfloat16)
    assert b.nbytes == 6
    assert b.to_list() == [1.0, 2.5, 1.015625]
    assert b.data == bytearray(
        struct.pack("<f", 1.0)[2:]
        + struct.pack("<f", 2.5)[2:]
        + struct.pack("<f", 1.015625)[2:]
    )


def test_buffer_rejects_misaligned_bytes():
    with pytest.raises(ValueError, match="do not fill"):
        Buffer(b"\x00\x01\x02", dtypes.int32)


def test_view_is_no_copy_sharing():
    b = Buffer([1, 2, 3, 4, 5, 6], dtypes.int32)
    v = reshape_view(b, (2, 3), (3, 1), 0, (3, 2))
    assert v.base is b
    assert materialize(v) == [1, 2, 3, 4, 5, 6]


def test_permute_expand_narrow():
    b = Buffer([1, 2, 3, 4, 5, 6], dtypes.int32)
    assert materialize(permute_view(b, (2, 3), (3, 1), 0, (1, 0))) == [1, 4, 2, 5, 3, 6]
    e = expand_view(b, (3,), (1,), 0, (2, 3))
    assert e.strides == (0, 1)
    assert materialize(e) == [1, 2, 3, 1, 2, 3]
    n = narrow_view(b, (2, 3), (3, 1), 0, 0, 1, 1)
    assert n.base is b
    assert materialize(n) == [4, 5, 6]


def test_reshape_non_contiguous_materializes():
    b = Buffer([1, 2, 3, 4, 5, 6], dtypes.int32)
    p = permute_view(b, (2, 3), (3, 1), 0, (1, 0))
    m = reshape_view(p, (2, 3), (1, 3), 0, (6,))
    assert m.base is not b
    assert materialize(m) == [1, 4, 2, 5, 3, 6]


def test_reshape_count_mismatch():
    b = Buffer([1, 2], dtypes.int32)
    with pytest.raises(ValueError, match="element count"):
        reshape_view(b, (2,), (1,), 0, (3,))


def test_permute_axes_validation():
    b = Buffer([1, 2], dtypes.int32)
    with pytest.raises(ValueError, match="permutation"):
        permute_view(b, (2,), (1,), 0, (1,))


def test_expand_validation():
    b = Buffer([1, 2, 3], dtypes.int32)
    with pytest.raises(ValueError, match="cannot expand"):
        expand_view(b, (3,), (1,), 0, (4,))
    with pytest.raises(ValueError, match="smaller rank"):
        expand_view(b, (2, 3), (3, 1), 0, (3,))


def test_narrow_bounds():
    b = Buffer([1, 2, 3, 4], dtypes.int32)
    with pytest.raises(ValueError, match="exceeds"):
        narrow_view(b, (4,), (1,), 0, 0, 3, 2)
    with pytest.raises(ValueError, match="symbolic"):
        narrow_view(b, (Var("B"),), (1,), 0, 0, 0, 1)


def test_symbolic_views_flow_without_binding():
    b = Var("B")
    buf = Buffer([10, 20], dtypes.int32)
    v = permute_view(buf, (b, 2), (2, 1), 0, (1, 0))
    assert v.shape == (2, b) and v.strides == (1, 2)
    e = expand_view(buf, (1,), (1,), 0, (b,))
    assert e.strides == (0,)
    with pytest.raises(KeyError, match="not bound"):
        materialize(v)


def test_view_rejects_unrealized_base():
    with pytest.raises(RuntimeError, match="unrealized"):
        View(None, (2,), (1,), 0)
