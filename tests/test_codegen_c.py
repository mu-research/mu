"""Region IR -> C codegen: structure, lowering shape, and execution parity."""

import numpy as np
import pytest

from mu.backends.c.region import lower_region
from mu.backends.c.runtime import compile_region
from mu.executor.interpreter import Executor
from mu.region_groups import build_region
from mu.region_ir import UnsupportedKernel
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.dtype import dtypes
from mu.tensor.core import Tensor


def realize_c(t):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    return out, ex


def _region_for(out):
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    ex = Executor(stitch)
    values = {}
    for node in stitch.topo_sort():
        if node.op in (Op.INPUT, Op.CONST):
            values[node] = ex._execute_node(node, values)
    compute = [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]
    return build_region(compute, out.node, lambda n: ex._resolve_for_kernel(n, values))


def test_region_structure():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    c = Tensor([5.0, 6.0])
    region = _region_for(a + b * c)
    assert region.name == "elementwise"
    assert len(region.buffers) == 4
    assert region.buffers[0].shape == (2,)
    assert region.buffers[0].name == "out"
    assert region.body[0].__class__.__name__ == "For"


def test_lowered_c_shape():
    a = Tensor([1.0, 2.0])
    src = lower_region(_region_for(a + a))
    assert "for (int64_t i0 = 0; i0 < 2; ++i0)" in src
    assert "out[" in src and "t0" in src


def test_compiled_matches_reference():
    n = 1024
    a = Tensor([float(i) for i in range(n)])
    b = Tensor([float(i + 1) for i in range(n)])
    c = Tensor([float(i + 2) for i in range(n)])
    d = Tensor([float(i + 3) for i in range(n)])
    out = a + b * c + d

    result, ex = realize_c(out)
    na = np.arange(n, dtype=np.float64)
    want = na + (na + 1) * (na + 2) + (na + 3)
    assert np.allclose(np.asarray(result.data, dtype=np.float64), want)

    interp = Executor(Stitch(out.node)).run()
    assert np.allclose(
        np.asarray(result.data, dtype=np.float64),
        np.asarray(interp.data, dtype=np.float64),
    )
    assert ex.stats["c_launches"] == 1
    assert ex.stats["launches"] == 1
    assert ex.stats["bytes_read"] == 4 * n * 4
    assert ex.stats["bytes_written"] == n * 4


def test_compiled_broadcast():
    a = Tensor([[1.0], [2.0]])
    b = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    result, ex = realize_c(a + b)
    assert result.data == [2.0, 3.0, 4.0, 6.0, 7.0, 8.0]
    assert ex.stats["c_launches"] == 1


def test_compiled_view_input():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = Tensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
    result, ex = realize_c(a.permute(1, 0) + b)
    assert result.data == [11.0, 24.0, 32.0, 45.0, 53.0, 66.0]
    assert ex.stats["c_launches"] == 1


def test_compiled_int_add_mul():
    a = Tensor([1, 2, 3, 4])
    b = Tensor([5, 6, 7, 8])
    result, ex = realize_c(a + b * a)
    assert result.data == [6, 14, 24, 36]
    assert ex.stats["c_launches"] == 1


def test_compiled_scalar_tensors():
    result, ex = realize_c(Tensor(2) + Tensor(3))
    assert result.data == [5]
    assert result.shape == ()
    assert ex.stats["c_launches"] == 1


def test_int_div_falls_back_to_interp():
    a = Tensor([1, 2, 4])
    b = Tensor([2, 4, 8])
    stitch = Stitch((a / b).node)
    ex = Executor(stitch)
    result = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    assert ex.stats["c_launches"] == 0
    assert result.data == pytest.approx([0.5, 0.5, 0.5])


def test_float16_and_bfloat16_compile_cleanly():
    for dtype, expected in (
        (dtypes.float16, [2.0, 4.0]),
        (dtypes.bfloat16, [2.0, 4.0]),
    ):
        a = Tensor([1.0, 2.0], dtype=dtype)
        out, ex = realize_c(a + a)
        assert out.dtype is dtype
        assert out.buffer.nbytes == 4
        assert out.data == expected
        assert ex.stats["c_launches"] == 1


def test_unsupported_dtype_raises():
    from mu.dtype import DType
    from mu.region_ir import (
        Axis,
        Buffer as RegionBuffer,
        For,
        Index,
        Load,
        Store,
        Region,
    )

    bad = DType("mystery", "float", 16, 99)
    a = RegionBuffer("a", (2,), (1,), bad)
    out = RegionBuffer("out", (2,), (1,), bad)
    region = Region(
        "copy",
        buffers=(out, a),
        body=(
            For(
                Axis("i", 2),
                (Store(out, Index((("i", 1),)), Load(a, Index((("i", 1),)))),),
            ),
        ),
    )
    with pytest.raises(UnsupportedKernel, match="no C type"):
        compile_region(region)
