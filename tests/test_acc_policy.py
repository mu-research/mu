"""Accumulation-dtype policy: explicit descriptor wins, CPU defaults stay."""

import pytest

from mu.backends.c.lower import lower
from mu.dim import strides_for_shape
from mu.dtype import dtypes
from mu.kernel_ir import Kernel, build_kernel
from mu.regions import AttentionRegion


def _buf(n):
    return ("buf", n.value, tuple(n.shape), tuple(strides_for_shape(n.shape)), 0)


def _reduce_kernel():
    from mu.tensor.core import Tensor

    node = Tensor([1.0, 2.0]).sum().node
    return build_kernel([node], node, _buf)


def _matmul_kernel():
    from mu.scheduler import Scheduler
    from mu.stitch import Stitch
    from mu.tensor.core import Tensor

    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    t = a.matmul(b)
    cand = Scheduler(Stitch(t.node)).schedule()[0]
    return build_kernel(list(cand.nodes), t.node, _buf)


def test_reduction_default_accumulates_in_double():
    src = lower(_reduce_kernel())
    assert "double acc = 0;" in src


def test_reduction_explicit_accumulator_wins():
    kernel = _reduce_kernel()
    kernel.acc_dtype = dtypes.float32
    src = lower(kernel)
    assert "float acc = 0;" in src
    assert "double acc" not in src


def test_matmul_default_accumulates_in_output_dtype():
    kernel = _matmul_kernel()
    src = lower(kernel)
    assert "float tile[" in src
    assert "double tile[" not in src


def test_matmul_explicit_accumulator_wins():
    kernel = _matmul_kernel()
    kernel.acc_dtype = dtypes.float64
    src = lower(kernel)
    assert "double tile[" in src


def test_acc_dtype_requires_a_stage():
    with pytest.raises(ValueError, match="acc_dtype"):
        Kernel(
            out_shape=(2,),
            out_strides=(1,),
            out_dtype=dtypes.float32,
            inputs=[],
            ops=[],
            node_dtypes=[],
            out_ref=None,
            acc_dtype=dtypes.float32,
        )


def test_region_numeric_policy_defaults_and_validation():
    desc = AttentionRegion(batch=8, heads=8, seq=1024, head_dim=64)
    assert (desc.dtype, desc.acc_dtype, desc.stat_dtype) == (
        "float32",
        "float32",
        "float32",
    )
    with pytest.raises(ValueError, match="acc_dtype"):
        AttentionRegion(batch=8, heads=8, seq=1024, head_dim=64, acc_dtype="float16")
    with pytest.raises(ValueError, match="stat_dtype"):
        AttentionRegion(batch=8, heads=8, seq=1024, head_dim=64, stat_dtype="float64")
